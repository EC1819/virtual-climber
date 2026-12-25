"""None of these tests climbs a test wall."""

import copy
import json
import math
import threading
from dataclasses import replace

import pytest

import height_slider
from attempt import FINISHED
from body import build_body, load_climber_measurements, scale_measurements
from height_slider import (
    FIRST_WAIT,
    NEXT_WAIT,
    NO_START,
    STRIP_HEIGHTS,
    HeightLab,
    RefusedWallError,
    Slider,
    feet_and_inches,
    next_height,
    previous_height,
)
from network_climber import choose_highest, climb, peeking_chooser
from random_wall import make_random_wall
from test_rules import CONFIG, make_wall

OWN = {"height": 160.7, "arm_span": None, "hand_strength": math.inf}
SEED = 3  # not in any of the three groups


def simple_chooser(height):
    """Always the highest move. It falls soon, so it is fast."""
    return choose_highest


def careful_chooser(height):
    """Peeks at the rules, so climbs are long and end in different ways."""
    body = build_body(scale_measurements(OWN, height))
    choosers = []

    def choose(situation):
        if not choosers:  # we only get to know the wall when the climb starts
            choosers.append(peeking_chooser(situation.wall, body, CONFIG))
        return choosers[0](situation)

    return choose


@pytest.fixture
def make_lab():
    labs = []

    def make(seed=SEED, measurements=OWN, chooser_for=simple_chooser):
        labs.append(HeightLab(seed, measurements, CONFIG, chooser_for))
        return labs[-1]

    yield make
    for lab in labs:
        lab.close()


@pytest.mark.parametrize("slider", [Slider(40, 600), Slider(0, 220), Slider(12.5, 333)])
def test_every_height_to_a_position_and_back(slider):
    for height in range(140, 201):
        assert slider.height_at(slider.x_of(height)) == height


def test_slider_positions_worked_out_by_hand():
    slider = Slider(left=40, width=600)  # 60 cm on 600 pixels: 10 pixels per cm

    assert slider.x_of(140) == 40
    assert slider.x_of(170) == 340
    assert slider.x_of(200) == 640
    assert slider.height_at(344) == 170  # closer to 170 than to 171
    assert slider.height_at(346) == 171


def test_slider_stops_at_both_ends():
    slider = Slider(left=40, width=600)

    assert slider.height_at(-500) == 140
    assert slider.height_at(5000) == 200


def test_keys_go_to_the_next_whole_cm():
    assert (previous_height(160.7), next_height(160.7)) == (160, 161)
    assert (previous_height(161), next_height(161)) == (160, 162)
    assert previous_height(140) == 140
    assert next_height(200) == 200


def test_feet_and_inches():
    assert feet_and_inches(140) == "4 ft 7 in"  # 55.1 inches
    assert feet_and_inches(160.7) == "5 ft 3 in"  # 63.3 inches
    assert feet_and_inches(182) == "6 ft 0 in"  # 71.7 inches, so not 5 ft 12 in
    assert feet_and_inches(200) == "6 ft 7 in"  # 78.7 inches


def test_strip_matches_single_climbs(make_lab):
    lab = make_lab(chooser_for=careful_chooser)

    assert list(lab.strip) == [
        140, 145, 150, 155, 160, 165, 170, 175, 180, 185, 190, 195, 200
    ]  # fmt: skip
    for height, ending in lab.strip.items():
        body = build_body(scale_measurements(OWN, height))
        alone = climb(make_random_wall(SEED), body, CONFIG, careful_chooser(height))
        assert ending == alone.ending

        # Clicking a box shows that same climb.
        lab.jump_to(height)
        assert lab.attempt == alone
        # The playback has another name for "no new moves", so compare the rest.
        played = lab.player.playback.attempt
        assert (played.moves, played.score) == (alone.moves, alone.score)
    assert len(set(lab.strip.values())) > 1  # not all the same, so this means something
    assert FINISHED in lab.strip.values()


def test_strip_is_worked_out_once_per_wall(make_lab, monkeypatch):
    climbs = []
    real_climb = height_slider.climb

    def counting_climb(*about):
        climbs.append(about)
        return real_climb(*about)

    monkeypatch.setattr(height_slider, "climb", counting_climb)
    lab = make_lab()
    assert len(climbs) == 13 + 1  # the strip, and the climb we watch
    lab.change_wall(1)
    lab.change_wall(-1)  # the strip of this wall is already known
    assert len(climbs) == 14 + 14 + 1


def test_starts_at_own_height_with_the_measured_body(make_lab):
    lab = make_lab()

    assert lab.height == 160.7
    assert lab.body == build_body(OWN)


def test_dragging_changes_the_size_and_letting_go_climbs_once(make_lab):
    lab = make_lab()
    for height in (170, 180, 190):
        lab.drag_to(height)
        assert lab.body.height == pytest.approx(height)
        assert lab.start_pose is not None
        assert lab.player is None  # no climb yet

    lab.let_go()
    player = lab.player
    assert player.run.body == lab.body
    lab.let_go()  # letting go of another key doesn't start again
    assert lab.player is player


def test_holding_an_arrow_key_keeps_going(make_lab):
    lab = make_lab()
    lab.press_arrow(1)
    assert lab.height == 161
    lab.advance(FIRST_WAIT - 0.01)
    assert lab.height == 161
    lab.advance(0.02 + 2 * NEXT_WAIT)
    assert lab.height == 164
    assert lab.player is None

    lab.let_go()
    assert lab.player is not None
    lab.advance(10)
    assert lab.height == 164
    assert lab.player.time == 10


def test_changing_the_height_changes_nothing_else(make_lab, tmp_path):
    path = tmp_path / "climber.json"
    path.write_text(json.dumps(OWN), encoding="utf-8")
    before = path.read_bytes()
    measurements = load_climber_measurements(tmp_path)
    lab = make_lab(measurements=measurements)
    wall = lab.wall
    fresh_copy = copy.deepcopy(wall)

    for height in (*range(140, 201, 7), 200, 140):
        lab.jump_to(height)

    assert lab.wall is wall
    assert wall == fresh_copy == make_random_wall(SEED)
    assert measurements == OWN
    assert path.read_bytes() == before
    assert [file.name for file in tmp_path.iterdir()] == ["climber.json"]


def test_test_walls_are_refused(make_lab):
    for seed in (40000, 40249, 50000, 50129, -1):
        with pytest.raises(RefusedWallError):
            make_lab(seed)

    # From the walls next to them, the window stays where it is and says why.
    for seed, step in ((39999, 1), (40250, -1), (0, -1)):
        lab = make_lab(seed)
        player = lab.player
        lab.change_wall(step)
        assert lab.seed == seed
        assert lab.player is player
        assert lab.notice
        lab.change_wall(-step)
        assert lab.seed == seed - step
        assert lab.notice == ""


def test_a_start_that_cannot_be_held(make_lab, monkeypatch):
    # The hands start 235 cm above the feet: too far for a short climber.
    wall = make_wall({0: (90, 30), 1: (110, 30), 2: (90, 265), 3: (110, 265), 4: (100, 300)})
    wall = replace(
        wall,
        start={"left_foot": 0, "right_foot": 1, "left_hand": 2, "right_hand": 3},
        finish={"left_hand": 4, "right_hand": 4},
    )
    monkeypatch.setattr(height_slider, "make_random_wall", lambda seed: wall)
    lab = make_lab()

    assert lab.strip[140] == NO_START
    assert lab.strip[200] != NO_START
    lab.jump_to(140)
    assert (lab.start_pose, lab.attempt, lab.player) == (None, None, None)
    lab.jump_to(200)
    assert lab.player is not None


def test_solver_answers_belong_to_one_wall_and_height(make_lab, monkeypatch):
    may_finish = threading.Event()

    def slow_solver(seed, body, config):
        assert may_finish.wait(timeout=10)
        climbable = body.height > 150
        return {"climbable": climbable, "best_energy_left": 41.26 if climbable else None}

    monkeypatch.setattr(height_slider, "solve_seed", slow_solver)
    lab = make_lab()
    assert lab.solver_message() == ""

    lab.jump_to(180)
    lab.ask_solver()
    assert lab.solver_message() == "Solving..."
    lab.jump_to(140)
    assert lab.solver_message() == ""  # we did not ask about 140 yet
    lab.ask_solver()

    may_finish.set()
    lab._solver.shutdown(wait=True)  # wait for both answers
    assert "can't climb this wall with 100 energy" in lab.solver_message()
    lab.jump_to(180)
    assert "Best possible energy left: 41.3" in lab.solver_message()
    lab.jump_to(181)
    assert lab.solver_message() == ""
    lab.jump_to(180)
    lab.change_wall(1)
    assert lab.solver_message() == ""


def test_the_real_solver_can_be_asked(make_lab):
    lab = make_lab()
    lab.jump_to(180)
    lab.ask_solver()
    lab._solver.shutdown(wait=True)

    answer = height_slider.solve_seed(SEED, lab.body, CONFIG)
    assert answer["climbable"]
    assert f"{answer['best_energy_left']:.1f}" in lab.solver_message()
