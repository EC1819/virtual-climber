"""None of these tests climbs a test wall."""

import copy
import json
import threading
from dataclasses import replace

import pytest

import body_sliders
from attempt import FINISHED
from body import build_body, load_climber_measurements, scale_measurements
from body_sliders import (
    FIRST_WAIT,
    HEIGHT,
    NEXT_WAIT,
    NO_START,
    RANGES,
    STRENGTH,
    STRIPS,
    WEIGHT,
    BodyLab,
    OutOfRangeError,
    RefusedWallError,
    Slider,
    feet_and_inches,
    next_value,
    previous_value,
)
from network_climber import choose_highest, climb, peeking_chooser
from random_wall import make_random_wall
from rules import ENERGY
from test_rules import CONFIG, make_wall

OWN = {"height": 160.7, "arm_span": None, "weight": 60, "hand_strength": 45}
SEED = 3  # not in any of the three groups


def simple_chooser(body):
    """Always the highest move. It falls soon, so it is fast."""
    return choose_highest


def careful_chooser(body):
    """Peeks at the rules, so climbs are long and end in different ways."""
    choosers = []

    def choose(situation):
        if not choosers:  # we only get to know the wall when the climb starts
            choosers.append(peeking_chooser(situation.wall, body, CONFIG))
        return choosers[0](situation)

    return choose


def body_of(height, weight, strength):
    """The same body as the window's, but made without it."""
    measurements = {**OWN, "weight": weight, "hand_strength": strength}
    return build_body(scale_measurements(measurements, height))


def fill_strips(lab):
    """Give the window enough frames for all boxes. No time passes in them."""
    for _ in range(40):
        lab.advance(0)
    for name in STRIPS:
        assert None not in lab.strip(name).values()


@pytest.fixture
def climbs(monkeypatch):
    """A list that gets the wall and body of every climb that is really made."""
    made = []

    def counting_climb(wall, body, *others):
        made.append((wall, body))
        return climb(wall, body, *others)

    monkeypatch.setattr(body_sliders, "climb", counting_climb)
    return made


@pytest.fixture
def make_lab():
    labs = []

    def make(seed=SEED, measurements=OWN, chooser_for=simple_chooser):
        labs.append(BodyLab(seed, measurements, CONFIG, chooser_for))
        return labs[-1]

    yield make
    for lab in labs:
        lab.close()


@pytest.mark.parametrize("left, width", [(456, 428), (0, 220), (12.5, 333)])
@pytest.mark.parametrize("name", [HEIGHT, WEIGHT, STRENGTH])
def test_every_value_to_a_position_and_back(name, left, width):
    lowest, highest = RANGES[name]
    slider = Slider(lowest, highest, left, width)
    for value in range(lowest, highest + 1):
        assert slider.value_at(slider.x_of(value)) == value


def test_slider_positions_worked_out_by_hand():
    slider = Slider(140, 200, left=40, width=600)  # 60 cm on 600 pixels: 10 per cm
    assert slider.x_of(140) == 40
    assert slider.x_of(170) == 340
    assert slider.x_of(200) == 640
    assert slider.value_at(344) == 170  # closer to 170 than to 171
    assert slider.value_at(346) == 171

    slider = Slider(10, 50, left=40, width=600)  # 40 kg on 600 pixels: 15 per kg
    assert slider.x_of(30) == 340
    assert slider.value_at(354) == 31


def test_slider_stops_at_both_ends():
    slider = Slider(40, 100, left=40, width=600)

    assert slider.value_at(-500) == 40
    assert slider.value_at(5000) == 100


def test_ranges_and_boxes():
    assert RANGES == {HEIGHT: (140, 200), WEIGHT: (40, 100), STRENGTH: (10, 50)}
    assert [len(values) for values in STRIPS.values()] == [13, 13, 9]
    assert list(STRIPS[STRENGTH]) == [10, 15, 20, 25, 30, 35, 40, 45, 50]


def test_keys_go_to_the_next_whole_value():
    assert previous_value(HEIGHT, 160.7) == 160
    assert next_value(HEIGHT, 160.7) == 161
    assert (previous_value(WEIGHT, 61), next_value(WEIGHT, 61)) == (60, 62)
    for name, (lowest, highest) in RANGES.items():
        assert previous_value(name, lowest) == lowest
        assert next_value(name, highest) == highest


def test_feet_and_inches():
    assert feet_and_inches(140) == "4 ft 7 in"  # 55.1 inches
    assert feet_and_inches(160.7) == "5 ft 3 in"  # 63.3 inches
    assert feet_and_inches(182) == "6 ft 0 in"  # 71.7 inches, so not 5 ft 12 in
    assert feet_and_inches(200) == "6 ft 7 in"  # 78.7 inches


def test_strips_match_single_climbs(make_lab):
    lab = make_lab(chooser_for=careful_chooser)
    # Another body than my own, so that every strip has to use all three values.
    for name, value in ((HEIGHT, 172), (WEIGHT, 70), (STRENGTH, 30)):
        lab.jump_to(name, value)
    fill_strips(lab)

    expected = {}
    for name, about in (
        (HEIGHT, lambda value: (value, 70, 30)),
        (WEIGHT, lambda value: (172, value, 30)),
        (STRENGTH, lambda value: (172, 70, value)),
    ):
        expected[name] = {}
        for value in STRIPS[name]:
            body = body_of(*about(value))
            chooser = careful_chooser(body)
            alone = climb(make_random_wall(SEED), body, CONFIG, chooser)
            expected[name][value] = alone.ending
        assert lab.strip(name) == expected[name]
        assert len(set(expected[name].values())) > 1  # so this means something

        # Clicking the last box shows that same climb.
        value = STRIPS[name][-1]
        before = lab.values[name]
        lab.jump_to(name, value)
        assert lab.attempt == alone
        # The playback has another name for "no new moves", so compare the rest.
        played = lab.player.playback.attempt
        assert (played.moves, played.score) == (alone.moves, alone.score)
        lab.jump_to(name, before)


def test_no_climb_is_made_twice(make_lab, climbs):
    lab = make_lab()
    fill_strips(lab)
    # My own 60 and 45 kg are boxes too, but 160.7 cm is not: 1 + 13 + 12 + 8.
    assert len(climbs) == 34

    lab.jump_to(WEIGHT, 80)  # this box was ready
    assert len(climbs) == 34
    fill_strips(lab)
    # Only the other two strips change. Their boxes at my own values were this climb.
    assert len(climbs) == 34 + 13 + 8

    lab.change_wall(1)
    fill_strips(lab)
    assert len(climbs) == 34 + 21 + 34
    lab.change_wall(-1)
    lab.go_back_to_own_body()
    fill_strips(lab)
    assert len(climbs) == 34 + 21 + 34


def test_at_most_one_climb_per_frame(make_lab, climbs):
    lab = make_lab()
    assert len(climbs) == 1  # the climb we watch
    lab.advance(0)
    assert len(climbs) == 1  # so in that frame no box is filled
    for total in range(2, 35):
        lab.advance(0)
        assert len(climbs) == total


def test_no_box_is_filled_while_dragging(make_lab, climbs):
    lab = make_lab()
    fill_strips(lab)
    before = len(climbs)
    weight_strip = lab.strip(WEIGHT)

    for weight in (72, 71, 72):
        lab.drag_to(WEIGHT, weight)
        lab.advance(0.1)
    assert len(climbs) == before
    # What we know already stays. The weight strip doesn't depend on my own weight.
    assert lab.strip(WEIGHT) == weight_strip
    assert set(lab.strip(HEIGHT).values()) == {None}
    assert set(lab.strip(STRENGTH).values()) == {None}

    lab.press_arrow(1)  # a held key is the same as dragging
    lab.advance(1)
    assert len(climbs) == before
    lab.let_go()
    assert len(climbs) == before + 1


def fake_endings(monkeypatch, lab, **green):
    """Say that only these boxes finish, and the body we have now does not."""

    def ending_with(values):
        changed = [name for name in STRIPS if values[name] != lab.values[name]]
        finishes = changed and values[changed[0]] in green.get(changed[0], ())
        return FINISHED if finishes else ENERGY

    monkeypatch.setattr(lab, "ending_with", ending_with)


@pytest.mark.parametrize(
    "green, message",
    [
        (
            {HEIGHT: [170, 175, 200], WEIGHT: [40, 45], STRENGTH: [10, 40]},
            "It would finish at 170 cm, at 45 kg, or with 40 kg per hand.",
        ),
        (
            {HEIGHT: [140, 150], STRENGTH: [50]},
            "It would finish at 150 cm or with 50 kg per hand.",
        ),
        ({WEIGHT: [90, 85]}, "It would finish at 85 kg."),
        ({WEIGHT: [55, 65]}, "It would finish at 55 kg."),  # equally near: the lower
        ({}, "No single slider would help here."),
    ],
    ids=["three", "two", "one", "equally near", "none"],
)
def test_helpful_changes(make_lab, monkeypatch, green, message):
    lab = make_lab(measurements={**OWN, "hand_strength": 30})
    fake_endings(monkeypatch, lab, **green)
    assert lab.help_message() == message


def test_no_help_when_it_finished_or_is_not_known_yet(make_lab, monkeypatch):
    lab = make_lab()
    assert lab.help_message() == ""  # the boxes aren't ready
    fill_strips(lab)
    assert lab.help_message() != ""
    lab.drag_to(WEIGHT, 70)
    assert lab.help_message() == ""

    lab.let_go()
    monkeypatch.setattr(lab, "ending_with", lambda values: FINISHED)
    assert lab.help_message() == ""


def test_what_helps_really_helps(make_lab):
    """Follow the message of a real climb, one change at a time."""
    lab = make_lab(chooser_for=careful_chooser)
    helped = 0
    for seed in range(5):
        lab.show_wall(seed)
        lab.go_back_to_own_body()
        fill_strips(lab)
        for name, strip in ((name, lab.strip(name)) for name in STRIPS):
            finishing = [value for value, ending in strip.items() if ending == FINISHED]
            if lab.help_message() and finishing:
                own = lab.own[name]
                nearest = min(finishing, key=lambda value: abs(value - own))
                assert f" {nearest} " in lab.help_message()
                lab.jump_to(name, nearest)
                assert lab.attempt.ending == FINISHED
                lab.go_back_to_own_body()
                helped += 1
    assert helped > 0


def test_starts_with_the_measured_body(make_lab):
    lab = make_lab()

    assert lab.values == {HEIGHT: 160.7, WEIGHT: 60, STRENGTH: 45}
    assert lab.body == build_body(OWN)


def test_missing_weight_and_strength_do_not_change_with_the_height(make_lab):
    lab = make_lab(measurements={"height": 160, "weight": None})
    weight = 22 * 1.6**2  # the estimate at my own height
    lab.jump_to(HEIGHT, 200)
    assert lab.body.height == 200
    assert lab.body.weight == pytest.approx(weight)
    assert lab.body.hand_strength == pytest.approx(weight / 2)


@pytest.mark.parametrize(
    "wrong, message",
    [
        ({"weight": 120}, "a weight from 40 to 100 kg, not 120"),
        ({"weight": 39.9}, "not 39.9"),
        ({"hand_strength": 55}, "a strength of one hand from 10 to 50 kg, not 55"),
    ],
)
def test_values_that_do_not_fit_on_a_slider(make_lab, wrong, message):
    with pytest.raises(OutOfRangeError, match=message):
        make_lab(measurements={**OWN, **wrong})


def test_dragging_changes_the_body_and_letting_go_climbs_once(make_lab):
    lab = make_lab()
    for height in (170, 180, 190):
        lab.drag_to(HEIGHT, height)
        assert lab.body.height == pytest.approx(height)
        assert (lab.body.weight, lab.body.hand_strength) == (60, 45)
        assert lab.start_pose is not None
        assert lab.player is None  # no climb yet

    lab.let_go()
    player = lab.player
    assert player.run.body == lab.body
    lab.let_go()  # letting go of another key doesn't start again
    assert lab.player is player

    lab.jump_to(WEIGHT, 75)
    lab.jump_to(STRENGTH, 20)
    assert lab.body == body_of(190, 75, 20)


def test_holding_an_arrow_key_keeps_going(make_lab):
    lab = make_lab()
    lab.press_arrow(1)
    assert lab.values[HEIGHT] == 161
    lab.advance(FIRST_WAIT - 0.01)
    assert lab.values[HEIGHT] == 161
    lab.advance(0.02 + 2 * NEXT_WAIT)
    assert lab.values[HEIGHT] == 164
    assert lab.player is None

    lab.let_go()
    assert lab.player is not None
    lab.advance(10)
    assert lab.values[HEIGHT] == 164
    assert lab.player.time == 10


def test_next_slider(make_lab):
    lab = make_lab()
    chosen = []
    for _ in range(4):
        chosen.append(lab.chosen)
        lab.choose_next_slider()
    assert chosen == [HEIGHT, WEIGHT, STRENGTH, HEIGHT]

    # With a key still held, the first slider is let go of first.
    lab.press_arrow(1)
    assert lab.player is None
    lab.choose_next_slider()
    assert lab.player is not None
    values = dict(lab.values)
    lab.advance(5)
    assert lab.values == values

    lab.jump_to(HEIGHT, 150)  # using a slider chooses it too
    assert lab.chosen == HEIGHT


def test_back_to_my_own_body(make_lab):
    lab = make_lab()
    first = lab.attempt
    for name, value in ((HEIGHT, 190), (WEIGHT, 95), (STRENGTH, 12)):
        lab.jump_to(name, value)
    assert lab.body != build_body(OWN)

    lab.go_back_to_own_body()
    assert lab.values == {HEIGHT: 160.7, WEIGHT: 60, STRENGTH: 45}
    assert lab.body == build_body(OWN)
    assert lab.attempt == first
    assert lab.player.time == 0

    # Also while a key is held: it lets go, and my own values stay as they are.
    lab.press_arrow(1)
    lab.go_back_to_own_body()
    lab.advance(5)
    assert lab.values == lab.own == {HEIGHT: 160.7, WEIGHT: 60, STRENGTH: 45}


def test_nothing_writes_to_climber_json(make_lab, tmp_path):
    path = tmp_path / "climber.json"
    path.write_text(json.dumps(OWN), encoding="utf-8")
    before = path.read_bytes()
    measurements = load_climber_measurements(tmp_path)
    lab = make_lab(measurements=measurements)
    wall = lab.wall
    fresh_copy = copy.deepcopy(wall)

    for name, (lowest, highest) in RANGES.items():
        for value in (*range(lowest, highest + 1, 7), highest, lowest):
            lab.jump_to(name, value)
            lab.advance(1)
    lab.go_back_to_own_body()
    fill_strips(lab)

    assert lab.wall is wall
    assert wall == fresh_copy == make_random_wall(SEED)
    assert measurements == OWN
    assert path.read_bytes() == before
    assert [file.name for file in tmp_path.iterdir()] == ["climber.json"]


def test_test_walls_are_refused(make_lab):
    for seed in (40000, 40249, 50000, 50129, 60000, 60129, 70000, 70129, -1):
        with pytest.raises(RefusedWallError):
            make_lab(seed)

    # From the walls next to them, the window stays where it is and says why.
    for seed, step in ((39999, 1), (40250, -1), (59999, 1), (69999, 1), (0, -1)):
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
    monkeypatch.setattr(body_sliders, "make_random_wall", lambda seed: wall)
    lab = make_lab()
    fill_strips(lab)

    assert lab.strip(HEIGHT)[140] == NO_START
    assert lab.strip(HEIGHT)[200] != NO_START
    lab.jump_to(HEIGHT, 140)
    assert (lab.start_pose, lab.attempt, lab.player) == (None, None, None)
    fill_strips(lab)
    # Being lighter or stronger doesn't make the arms longer.
    assert set(lab.strip(WEIGHT).values()) == {NO_START}
    assert lab.help_message() != ""
    lab.jump_to(HEIGHT, 200)
    assert lab.player is not None


def test_solver_answers_belong_to_one_wall_and_body(make_lab, monkeypatch):
    may_finish = threading.Event()

    def slow_solver(seed, body, config):
        assert may_finish.wait(timeout=10)
        climbable = body.height > 150
        return {"climbable": climbable, "best_energy_left": 41.26 if climbable else None}

    monkeypatch.setattr(body_sliders, "solve_seed", slow_solver)
    lab = make_lab()
    assert lab.solver_message() == ""

    lab.jump_to(HEIGHT, 180)
    lab.ask_solver()
    assert lab.solver_message() == "Solving..."
    lab.jump_to(HEIGHT, 140)
    assert lab.solver_message() == ""  # we did not ask about 140 yet
    lab.ask_solver()

    may_finish.set()
    lab._solver.shutdown(wait=True)  # wait for both answers
    assert "can't climb this wall with 100 energy" in lab.solver_message()
    lab.jump_to(HEIGHT, 180)
    assert "Best possible energy left: 41.3" in lab.solver_message()
    for name, other in ((HEIGHT, 181), (WEIGHT, 61), (STRENGTH, 44)):
        before = lab.values[name]
        lab.jump_to(name, other)
        assert lab.solver_message() == ""
        lab.jump_to(name, before)
        assert lab.solver_message() != ""
    lab.change_wall(1)
    assert lab.solver_message() == ""


def test_the_real_solver_can_be_asked(make_lab):
    lab = make_lab()
    lab.jump_to(HEIGHT, 180)
    lab.ask_solver()
    lab._solver.shutdown(wait=True)

    answer = body_sliders.solve_seed(SEED, lab.body, CONFIG)
    assert answer["climbable"]
    assert f"{answer['best_energy_left']:.1f}" in lab.solver_message()
