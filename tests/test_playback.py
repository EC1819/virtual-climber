import json
import math
from dataclasses import replace

import pytest

from attempt import FINISHED, OUT_OF_MOVES, run_attempt
from evolution import EvolutionConfig, evolve
from playback import (
    DROP_TIME,
    HANG_TIME,
    LAND_TIME,
    REST_TIME,
    SLIDE_TIME,
    SWING,
    Player,
    ReplayError,
    drop_pose,
    first_finished_generation,
    frame_at,
    land_pose,
    load_run,
    make_playback,
    make_player,
    swing_path,
)
from pose import build_pose
from rules import BALANCE, REACH, STRENGTH, Move, PositionCache
from run_evolution import save_results
from test_attempt import CLIMB_TO_FINISH
from test_rules import BODY, CONFIG, WALL
from test_strength import BODY as CLIMBER
from test_strength import HIGH_HANDS, LOW_HANDS, make_wall

STEP = SLIDE_TIME + REST_TIME
FAR_FUTURE = 1000


@pytest.fixture
def saved_file(tmp_path):
    settings = EvolutionConfig(
        generations=12, population=40, elites=3, parents=10, mutation_rate=0.08
    )
    history = evolve(1, settings, BODY, WALL, CONFIG)
    path = tmp_path / "seed_1.json"
    measurements = {"height": 160.7, "hand_strength": math.inf}  # as BODY
    save_results(path, 1, history, measurements, WALL, CONFIG, settings)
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


def test_file_from_before_weight_and_strength_is_an_error(saved_file):
    path, _ = saved_file
    data = json.loads(path.read_text(encoding="utf-8"))
    for name in ("effort_cost", "crossing_cost", "effort_weight", "wall_distance"):
        del data["config"][name]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReplayError, match="Run run_evolution.py again"):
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


def test_only_the_moving_limb_leaves_its_hold(saved_file):
    run = make_run(saved_file, (CLIMB_TO_FINISH, finish_score()))
    playback = make_playback(run, 1)
    for index, move in enumerate(CLIMB_TO_FINISH):
        state = playback.states[index]
        for number in range(31):
            time = REST_TIME + index * STEP + SLIDE_TIME * number / 30
            for name, limb in frame_at(playback, time).pose.limbs.items():
                if name != move.limb:
                    assert limb.end == pytest.approx(WALL.holds[getattr(state, name)])


@pytest.mark.parametrize("body_center, side", [((50, 0), 1), ((50, 90), -1)])
def test_a_swing_goes_away_from_the_body_and_ends_on_the_hold(body_center, side):
    start, end = (0, 40), (100, 40)  # the body is below or above this path
    path = [swing_path(start, end, body_center, part / 10) for part in range(11)]

    assert path[0] == start
    assert path[10] == end
    assert path[5] == pytest.approx((50, 40 + side * SWING * 100))
    assert all(side * (y - 40) > 0 for _, y in path[1:10])


def make_fall(saved_file):
    """One good move, then a hand that reaches for a hold that is too far."""
    good, too_far = Move("left_foot", 5), Move("left_hand", 12)
    run = make_run(saved_file, ([good, too_far], 98.75))
    playback = make_playback(run, 1)
    assert playback.attempt.ending == REACH
    return playback


def lowest_point(pose):
    limbs = pose.limbs.values()
    return min(point[1] for limb in limbs for point in (limb.joint, limb.end))


def test_fall_shows_its_reason_and_drops_to_the_floor(saved_file):
    playback = make_fall(saved_file)

    def lowest(frame):
        return lowest_point(frame.pose)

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
    assert landed.moving_limb is None  # no yellow line after letting go


def test_nothing_is_ever_below_the_floor_during_a_fall(saved_file):
    playback = make_fall(saved_file)
    let_go = REST_TIME + STEP + SLIDE_TIME + HANG_TIME
    for number in range(round((DROP_TIME + LAND_TIME) * 100) + 1):
        pose = frame_at(playback, let_go + number / 100).pose
        assert lowest_point(pose) >= -1e-9  # rounding
        if number / 100 > DROP_TIME:  # landing and standing up
            for foot in ("left_foot", "right_foot"):
                assert pose.limbs[foot].end[1] == pytest.approx(0)

    end = frame_at(playback, FAR_FUTURE)
    assert lowest_point(end.pose) == pytest.approx(0)
    assert "Fell: reach" in end.message


def test_a_fall_starts_in_the_pose_on_the_wall_and_never_goes_up():
    # The feet are high, so the hips are already lower than in a normal landing.
    targets = {
        "left_hand": (80, 140),
        "right_hand": (120, 140),
        "left_foot": (70, 25),
        "right_foot": (130, 25),
    }
    held = build_pose(BODY, (100, 45), targets)
    first = drop_pose(BODY, held, 0)
    for name, limb in held.limbs.items():
        assert first.limbs[name].joint == pytest.approx(limb.joint)
        assert first.limbs[name].end == pytest.approx(limb.end)

    for number in range(101):
        dropping = drop_pose(BODY, held, number / 100)
        assert dropping.hip_center[1] <= 45
        assert lowest_point(dropping) >= -1e-9
        assert lowest_point(land_pose(BODY, held, number / 100)) >= -1e-9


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


# The effort, worked out by hand. The climber of test_strength.py hangs 24 cm from
# the wall, weighs 60 kg and can hold 30 kg with one hand. Every wall below keeps
# the hips between the feet, so the force is only the pull: 24 / height difference.


def play_one_move(wall, move, body=CLIMBER, **start):
    """Play this move from a start with every limb on its own hold."""
    limbs = {"left_foot": 0, "right_foot": 1, "left_hand": 2, "right_hand": 3}
    top = {9: (100, 335)}  # never reached
    wall = replace(
        wall,
        holds={**wall.holds, **top},
        start={**limbs, **start},
        finish={"left_hand": 9, "right_hand": 9},
    )
    attempt = run_attempt([move], body, wall, CONFIG)
    return make_player(0, wall, body, CONFIG, attempt).playback


def efforts(playback):
    """The effort at five moments of a climb with one move."""
    let_go = REST_TIME + SLIDE_TIME + HANG_TIME
    times = {
        "before": 0,
        "during": REST_TIME + SLIDE_TIME / 2,
        "arrived": REST_TIME + SLIDE_TIME + 0.01,
        "dropping": let_go + 0.01,
        "end": FAR_FUTURE,
    }
    return {name: frame_at(playback, time).effort for name, time in times.items()}


def test_effort_before_during_and_after_a_move():
    wall = make_wall({**HIGH_HANDS.holds, 4: (85, 220)})
    shown = efforts(play_one_move(wall, Move("left_hand", 4)))

    # The hands are 120 cm above the feet: 24 / 120 x 60 = 12 kg, 6 in each hand.
    assert shown["before"] == pytest.approx(6 / 30)
    # One hand holds all 12 kg.
    assert shown["during"] == pytest.approx(12 / 30)
    # The hands are now at 220 and 160, so 150 cm above the feet on average:
    # 24 / 150 x 60 = 9.6 kg, 4.8 in each hand.
    for moment in ("arrived", "dropping", "end"):  # nobody drops here
        assert shown[moment] == pytest.approx(4.8 / 30)


def test_effort_if_one_hand_is_too_weak_during_the_move():
    playback = play_one_move(LOW_HANDS, Move("left_hand", 4))
    assert playback.attempt.ending == STRENGTH

    # 24 / 40 x 60 = 36 kg. That is 18 for each hand, but too much for one.
    assert efforts(playback) == {
        "before": pytest.approx(18 / 30),
        "during": 1,
        "arrived": 1,
        "dropping": 0,
        "end": 0,
    }


def test_effort_if_only_the_new_position_is_too_heavy():
    # These hands can only hold 10 kg each. The left foot goes up to 110 cm.
    wall = make_wall(
        {0: (90, 60), 1: (110, 40), 2: (85, 140), 3: (115, 140), 4: (55, 110)}
    )
    weak = replace(CLIMBER, hand_strength=10)
    playback = play_one_move(wall, Move("left_foot", 4), body=weak)
    assert playback.attempt.ending == STRENGTH

    # Before: the feet are at 50 cm on average, so 24 / 90 x 60 = 16 kg, 8 each.
    # During: only the lower foot is left, so 24 / 100 x 60 = 14.4 kg, 7.2 each.
    # After: the feet are at 75 cm, so 24 / 65 x 60 = 22 kg, and 11 is too much.
    assert efforts(playback) == {
        "before": pytest.approx(0.8),
        "during": pytest.approx(0.72),
        "arrived": 1,
        "dropping": 0,
        "end": 0,
    }


def test_effort_in_a_fall_for_another_reason():
    playback = play_one_move(HIGH_HANDS, Move("left_hand", 9))
    assert playback.attempt.ending == REACH

    # One hand holds the 12 kg until the climber lets go.
    assert efforts(playback) == {
        "before": pytest.approx(0.2),
        "during": pytest.approx(0.4),
        "arrived": pytest.approx(0.4),
        "dropping": 0,
        "end": 0,
    }


def test_effort_stays_the_same_if_there_is_no_position_without_the_limb():
    # Only one hand is on the wall, and that is the one that moves.
    move = Move("right_hand", 2)
    playback = play_one_move(HIGH_HANDS, move, left_hand=None)
    assert playback.attempt.ending == BALANCE

    shown = efforts(playback)
    assert shown["before"] == shown["during"] == shown["arrived"] == pytest.approx(0.4)
    assert shown["dropping"] == 0
