import json
import math

import pytest

from attempt import FINISHED, OUT_OF_MOVES, run_attempt
from evolution import EvolutionConfig, evolve
from playback import (
    DROP_TIME,
    HANG_TIME,
    REST_TIME,
    SLIDE_TIME,
    Player,
    ReplayError,
    first_finished_generation,
    frame_at,
    load_run,
    make_playback,
)
from rules import REACH, Move, PositionCache
from run_evolution import save_results
from test_attempt import CLIMB_TO_FINISH
from test_rules import BODY, CONFIG, WALL

STEP = SLIDE_TIME + REST_TIME
FAR_FUTURE = 1000


@pytest.fixture
def saved_file(tmp_path):
    settings = EvolutionConfig(
        generations=12, population=40, elites=3, parents=10, mutation_rate=0.08
    )
    history = evolve(1, settings, BODY, WALL, CONFIG)
    path = tmp_path / "seed_1.json"
    save_results(path, 1, history, {"height": 160.7}, WALL, CONFIG, settings)
    return path, history


def make_run(saved_file, *candidates_and_scores):
    """A saved run with these candidates, instead of the evolved ones."""
    run = load_run(saved_file[0])
    run.candidates[:] = [candidate for candidate, _ in candidates_and_scores]
    run.scores[:] = [score for _, score in candidates_and_scores]
    return run


def finish_score():
    return run_attempt(CLIMB_TO_FINISH, BODY, WALL, CONFIG).score


def test_loaded_run_gives_the_saved_scores(saved_file):
    path, history = saved_file
    run = load_run(path)

    assert (run.seed, run.wall, run.body, run.config) == (1, WALL, BODY, CONFIG)
    assert len(run.scores) == len(history) == 12
    for number, generation in enumerate(history, start=1):
        attempt = make_playback(run, number).attempt
        assert attempt == generation.best_attempt
        assert attempt.score == run.scores[number - 1]


def test_changed_score_is_an_error(saved_file):
    run = make_run(saved_file, (CLIMB_TO_FINISH, 123))
    with pytest.raises(ReplayError, match="123.00 was saved"):
        make_playback(run, 1)


def test_file_without_a_wall_is_an_error(saved_file):
    path, _ = saved_file
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["wall"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReplayError, match="without its wall"):
        load_run(path)


def test_slides_start_and_end_at_the_right_places(saved_file):
    run = make_run(saved_file, (CLIMB_TO_FINISH, finish_score()))
    playback = make_playback(run, 1)
    cache = PositionCache(BODY, WALL, CONFIG)

    for index, move in enumerate(CLIMB_TO_FINISH):
        before, after = playback.states[index], playback.states[index + 1]
        start = REST_TIME + index * STEP
        first = frame_at(playback, start + 1e-6)
        middle = frame_at(playback, start + SLIDE_TIME / 2)
        last = frame_at(playback, start + SLIDE_TIME + 1e-6)

        hips_before = cache.find_position(before)[0].hip_center
        hips_after = cache.find_position(after)[0].hip_center
        halfway = [(a + b) / 2 for a, b in zip(hips_before, hips_after)]
        assert first.pose.hip_center == pytest.approx(hips_before, abs=0.01)
        assert middle.pose.hip_center == pytest.approx(halfway)
        assert last.pose.hip_center == pytest.approx(hips_after)

        for limb in first.pose.limbs:
            old_hold = WALL.holds[getattr(before, limb)]
            new_hold = WALL.holds[getattr(after, limb)]
            assert first.pose.limbs[limb].end == pytest.approx(old_hold, abs=0.01)
            assert last.pose.limbs[limb].end == pytest.approx(new_hold)

        assert first.moving_limb == move.limb
        assert first.move_number == index + 1
        assert (first.energy, last.energy) == (before.energy, after.energy)

    end = frame_at(playback, FAR_FUTURE)
    assert playback.attempt.ending == FINISHED
    assert end.message == "Reached the top!"
    assert end.move_number == len(CLIMB_TO_FINISH)


def test_elbows_and_knees_never_jump(saved_file):
    run = make_run(saved_file, (CLIMB_TO_FINISH, finish_score()))
    playback = make_playback(run, 1)
    seconds = REST_TIME + len(CLIMB_TO_FINISH) * STEP
    frames = [
        frame_at(playback, number / 60).pose.limbs
        for number in range(math.ceil(seconds * 60) + 1)
    ]

    largest = max(
        math.dist(before[limb].joint, after[limb].joint)
        for before, after in zip(frames, frames[1:])
        for limb in before
    )
    assert largest <= 15  # cm between two frames


def test_fall_shows_its_reason_and_drops_to_the_floor(saved_file):
    good, too_far = Move("left_foot", 5), Move("left_hand", 12)
    run = make_run(saved_file, ([good, too_far], 98.75))
    playback = make_playback(run, 1)
    assert playback.attempt.ending == REACH

    def lowest(frame):
        limbs = frame.pose.limbs.values()
        return min(point[1] for limb in limbs for point in (limb.joint, limb.end))

    failed = REST_TIME + STEP  # when the second move starts
    reaching = frame_at(playback, failed + SLIDE_TIME / 2)
    hanging = frame_at(playback, failed + SLIDE_TIME + HANG_TIME / 2)
    landed = frame_at(playback, failed + SLIDE_TIME + HANG_TIME + DROP_TIME + 0.01)

    assert reaching.message == ""
    assert "Fell: reach" in hanging.message
    assert "left hand to hold 12" in hanging.message
    assert (hanging.move_number, hanging.moving_limb) == (2, "left_hand")
    assert hanging.pose.hip_center == playback.hip_centers[1]
    assert lowest(hanging) == pytest.approx(30)  # the right foot, still on hold 1
    assert lowest(landed) == pytest.approx(0)
    assert landed.message == hanging.message


def test_skipped_moves_are_not_shown(saved_file):
    illegal = Move("left_foot", 1)
    run = make_run(saved_file, ([illegal, Move("left_foot", 5)], 98.75))
    playback = make_playback(run, 1)

    assert playback.attempt.moves == (Move("left_foot", 5),)
    assert playback.attempt.ending == OUT_OF_MOVES
    assert frame_at(playback, 0).move_number == 0
    assert frame_at(playback, FAR_FUTURE).move_number == 1
    assert frame_at(playback, FAR_FUTURE).message == "Out of moves."


def test_player_controls(saved_file):
    stay = ([], 86.25)
    finish = (CLIMB_TO_FINISH, finish_score())
    player = Player(make_run(saved_file, stay, stay, finish, finish))

    player.show_generation(0)
    assert player.generation == 1  # cannot go before the first
    player.show_generation(99)
    assert player.generation == 4  # or after the last
    player.show_first_finish()
    assert player.generation == 3

    player.advance(1)
    player.toggle_pause()
    player.advance(1)
    assert player.time == 1  # time stands still while paused
    player.restart()
    assert (player.time, player.paused) == (0, False)


def test_first_finish_when_nobody_finished(saved_file):
    run = make_run(saved_file, ([], 86.25))
    assert first_finished_generation(run) is None

    player = Player(run)
    player.show_first_finish()
    assert player.generation == 1
    assert "No generation finished" in player.notice
