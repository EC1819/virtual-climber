"""The window is drawn without a screen, as in test_drawing.py."""

import json
from dataclasses import asdict, replace

import pygame
import pytest

import body_lab
import body_options
import body_sliders
import chosen_climber
import drawing
from attempt import FINISHED
from body import load_climber_measurements
from body_lab import (
    BARS_Y,
    FIRST_SLIDER_Y,
    MESSAGE_GAP,
    MESSAGES_Y,
    PANEL_WIDTH,
    TEXT_WIDTH,
    draw_lab,
    draw_messages,
    handle_event,
    make_rows,
)
from body_sliders import HEIGHT, NO_START, RANGES, STRENGTH, STRIPS, WEIGHT
from colors import (
    BACKGROUND,
    BOX_CHOSEN_COLOR,
    BOX_ENERGY_COLOR,
    BOX_FELL_COLOR,
    BOX_FINISHED_COLOR,
    BOX_NO_MOVES_COLOR,
    BOX_NO_START_COLOR,
    EFFORT_HIGH_COLOR,
    SHIRT_COLOR,
    SLIDER_COLOR,
    TEXT_COLOR,
)
from features import OwnBody
from game import FALL_MESSAGES, fall_message
from network import MoveNetwork, WasteNetwork, save_network
from network_climber import NO_NEW_MOVES
from pictures import WallPicture
from rules import BALANCE, ENERGY, REACH, STRENGTH as TOO_WEAK, Move
from test_body_sliders import (  # noqa: F401
    OWN,
    SEED,
    careful_chooser,
    fill_strips,
    make_lab,
)
from test_drawing import click, count_pixels, no_screen, press  # noqa: F401
from test_rules import CONFIG


class Window:
    """Everything the window's own loop has, to use one event at a time."""

    def __init__(self, lab):
        self.lab = lab
        self.surface = drawing.open_window(lab.wall, PANEL_WIDTH)
        self.rows = make_rows(lab.wall)
        self.wall_picture = WallPicture(lab.wall)

    def send(self, event):
        handle_event(event, self.lab, self.wall_picture, self.rows)

    def draw(self):
        draw_lab(self.surface, self.lab, self.wall_picture, self.rows)

    def row(self, name):
        return next(row for row in self.rows if row.name == name)

    def slider_place(self, name, value):
        row = self.row(name)
        return round(row.slider.x_of(value)), row.line_y


@pytest.fixture
def window(make_lab):  # noqa: F811
    return Window(make_lab())


def move_mouse(position, pressed=True):
    return pygame.event.Event(
        pygame.MOUSEMOTION, pos=position, rel=(0, 0), buttons=(int(pressed), 0, 0)
    )


def release_mouse(position):
    return pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=position)


def release_key(key):
    return pygame.event.Event(pygame.KEYUP, key=key)


def test_the_layout(window):
    assert window.surface.get_size() == (920, 720)
    assert [row.top for row in window.rows] == [236, 358, 480]
    assert [row.line_y for row in window.rows] == [278, 400, 522]
    for row in window.rows:
        first, last = (row.box(value) for value in RANGES[row.name])
        assert (first.left, first.top, first.size) == (440, row.top + 62, (32, 26))
        assert last.right == 900


@pytest.mark.parametrize(
    "name, first, second", [(HEIGHT, 165, 190), (WEIGHT, 52, 91), (STRENGTH, 11, 49)]
)
def test_dragging_a_slider_with_the_mouse(window, name, first, second):
    lab = window.lab
    others = {other: value for other, value in OWN.items() if other in STRIPS}
    del others[name]
    window.send(move_mouse(window.slider_place(name, first), pressed=False))
    assert lab.values == lab.own  # only moving over it does nothing

    window.send(click(window.slider_place(name, first)))
    assert (lab.values, lab.player) == ({**others, name: first}, None)
    assert lab.chosen == name
    window.draw()
    # The mouse may leave the slider, and even go over another one.
    x, _ = window.slider_place(name, second)
    for row in window.rows:
        window.send(move_mouse((x, row.line_y)))
        assert (lab.values, lab.player) == ({**others, name: second}, None)
    window.send(release_mouse((0, 0)))
    assert lab.values[name] == second
    assert lab.player is not None

    window.send(move_mouse(window.slider_place(name, first)))
    assert lab.values[name] == second  # after letting go, it stays


def test_clicking_every_box_jumps_to_its_value(window):
    for name, values in STRIPS.items():
        for value in values:
            place = window.row(name).box(value).center
            expected = {**window.lab.values, name: value}
            window.send(click(place))
            assert window.lab.values == expected
            assert window.lab.chosen == name
            assert not window.lab.dragging
            window.send(release_mouse(place))
            assert window.lab.values == expected


def test_boxes_are_under_their_values_and_do_not_overlap(window):
    for row in window.rows:
        boxes = [row.box(value) for value in STRIPS[row.name]]
        for value, box in zip(STRIPS[row.name], boxes):
            assert box.centerx == window.slider_place(row.name, value)[0]
            assert window.surface.get_rect().contains(box)
            assert not any(other.is_on_slider(box.midtop) for other in window.rows)
        for left, right in zip(boxes, boxes[1:]):
            assert left.right < right.left


def test_keys(window):
    lab = window.lab
    window.send(press(pygame.K_RIGHT))
    assert (lab.values[HEIGHT], lab.player) == (161, None)
    window.send(release_key(pygame.K_RIGHT))
    assert lab.player is not None
    window.send(press(pygame.K_LEFT))
    window.send(release_key(pygame.K_LEFT))
    assert lab.values[HEIGHT] == 160

    # Tab goes to the weight and then to the strength.
    for name, value in ((WEIGHT, 59), (STRENGTH, 44)):
        window.send(press(pygame.K_TAB))
        assert lab.chosen == name
        window.send(press(pygame.K_LEFT))
        window.send(release_key(pygame.K_LEFT))
        assert lab.values[name] == value
    assert lab.values == {HEIGHT: 160, WEIGHT: 59, STRENGTH: 44}

    lab.advance(1)
    window.send(press(pygame.K_SPACE))
    lab.advance(1)
    assert (lab.player.time, lab.player.paused) == (1, True)
    window.send(press(pygame.K_r))
    assert (lab.player.time, lab.player.paused) == (0, False)

    window.send(press(pygame.K_UP))
    assert (lab.seed, lab.values[HEIGHT]) == (SEED + 1, 160)
    window.send(press(pygame.K_DOWN))
    assert lab.seed == SEED

    window.send(press(pygame.K_s))
    assert lab.solver_message() != ""

    window.send(press(pygame.K_b))
    assert lab.values == lab.own
    assert lab.player is not None

    # While a slider is dragged there is no climb to pause or replay.
    window.send(click(window.slider_place(HEIGHT, 170)))
    window.send(press(pygame.K_SPACE))
    window.send(press(pygame.K_r))
    assert lab.player is None


def test_b_during_a_drag_lets_go_of_the_slider(window):
    window.send(click(window.slider_place(WEIGHT, 90)))
    window.send(press(pygame.K_b))
    window.send(move_mouse(window.slider_place(WEIGHT, 95)))
    assert window.lab.values == window.lab.own


def test_every_box_has_the_color_of_its_ending(window, monkeypatch):
    colors = {
        FINISHED: BOX_FINISHED_COLOR,
        REACH: BOX_FELL_COLOR,
        BALANCE: BOX_FELL_COLOR,
        TOO_WEAK: BOX_FELL_COLOR,
        ENERGY: BOX_ENERGY_COLOR,
        NO_NEW_MOVES: BOX_NO_MOVES_COLOR,
        NO_START: BOX_NO_START_COLOR,
        None: BACKGROUND,  # not ready
    }
    assert len(set(colors.values())) == 6  # all three falls are red
    strips = {
        name: dict(zip(values, list(colors) * 2)) for name, values in STRIPS.items()
    }
    window.lab.jump_to(HEIGHT, 150)
    monkeypatch.setattr(window.lab, "strip", strips.get)
    window.draw()

    for row in window.rows:
        for value, ending in strips[row.name].items():
            box = row.box(value)
            # Near the left edge, where the number does not reach.
            place = (box.left + 3, box.centery)
            assert window.surface.get_at(place)[:3] == colors[ending]
            if ending is None:
                assert window.surface.get_at(box.midtop)[:3] == SLIDER_COLOR
        # 150 cm, 60 kg and 45 kg are all boxes.
        chosen = row.box(window.lab.values[row.name])
        outline = window.surface.get_at((chosen.centerx, chosen.top - 2))
        assert outline[:3] == BOX_CHOSEN_COLOR


def test_only_the_chosen_slider_has_a_ring(window):
    # Away from my own values, because the marks there are white too.
    window.lab.values = {HEIGHT: 180, WEIGHT: 80, STRENGTH: 20}
    for name in STRIPS:
        window.lab.chosen = name
        window.draw()
        for row in window.rows:
            x, y = window.slider_place(row.name, window.lab.values[row.name])
            above = window.surface.get_at((x, y - body_lab.KNOB_RADIUS - 2))[:3]
            assert (above == BOX_CHOSEN_COLOR) == (row.name == name)


def test_marks_show_my_own_values(window):
    """They can also be seen when the slider is there, and when it is not."""
    for values in (window.lab.own, {HEIGHT: 180, WEIGHT: 80, STRENGTH: 20}):
        window.lab.values = values
        window.draw()
        for row in window.rows:
            x = int(row.slider.x_of(window.lab.own[row.name]))
            around = {window.surface.get_at((x + i, row.line_y - 15))[:3] for i in (0, 1)}
            assert TEXT_COLOR in around


def test_the_effort_bar_is_only_there_during_a_climb(window, monkeypatch):
    def red_pixels():
        window.draw()
        left = window.surface.get_width() - PANEL_WIDTH
        height = MESSAGES_Y - BARS_Y
        bars = window.surface.subsurface((left, BARS_Y, PANEL_WIDTH, height))
        return count_pixels(bars, EFFORT_HIGH_COLOR)

    player = window.lab.player
    frame = replace(player.frame(), effort=0.9)  # the energy is 100, so green
    monkeypatch.setattr(player, "frame", lambda: frame)
    filled = round(drawing.TEXT_WIDTH * 0.9)
    assert red_pixels() == filled * drawing.BAR_THICKNESS

    window.lab.drag_to(HEIGHT, 170)
    assert red_pixels() == 0


def test_the_longest_messages_stay_above_the_sliders(window):
    falls = [fall_message(Move("right_hand", 13), reason) for reason in FALL_MESSAGES]
    texts = (
        max(falls, key=len),
        "It would finish at 200 cm, at 100 kg, or with 50 kg per hand.",
        "Solver: this climber can climb this wall. Best possible energy left: 100.0",
        "Wall 40000 is a test wall. This window doesn't use those.",
    )
    assert draw_messages(window.surface, texts, 440) - MESSAGE_GAP <= FIRST_SLIDER_Y


def test_titles_fit_on_one_line():
    for name, value in ((HEIGHT, 188.8), (WEIGHT, 88.8), (STRENGTH, 48.8)):
        width, _ = drawing.load_font(28).size(body_lab.title_of(name, value))
        assert width <= TEXT_WIDTH
    assert body_lab.title_of(HEIGHT, 160.7) == "Height: 160.7 cm (5 ft 3 in)"
    assert body_lab.title_of(WEIGHT, 56.8137) == "Weight: 56.8 kg"
    assert body_lab.title_of(STRENGTH, 30.0) == "One hand can hold: 30 kg"


def test_help_lines_fit_in_their_columns(window, monkeypatch):
    """Also if the text is 5% wider, because not every computer draws it the same."""
    drawn = {}  # for every text: where it starts, its size and the width it gets

    def watched_draw_text(surface, text, x, y, size=22, width=drawing.TEXT_WIDTH):
        drawn[text] = x, size, width
        return drawing.draw_text(surface, text, x, y, size, width)

    monkeypatch.setattr(body_lab, "draw_text", watched_draw_text)
    window.draw()

    left = window.surface.get_width() - PANEL_WIDTH
    middle = left + body_lab.SECOND_HELP_COLUMN
    columns = (
        (body_lab.HELP_LINES, left, middle),
        (body_lab.MORE_HELP_LINES, middle, left + TEXT_WIDTH),
    )
    for lines, start, end in columns:
        for text in lines:
            x, size, width = drawn[text]
            assert x == start
            assert x + width <= end
            assert drawing.load_font(size).size(text)[0] * 1.05 <= width


def test_the_climber_grows_while_dragging(window):
    shirts = []
    for height in (140, 170, 200):
        window.lab.drag_to(HEIGHT, height)
        window.draw()
        shirts.append(count_pixels(window.surface, SHIRT_COLOR))
    assert shirts[0] < shirts[1] < shirts[2]


def test_every_moment_of_every_climb_can_be_drawn(make_lab):  # noqa: F811
    window = Window(make_lab(chooser_for=careful_chooser))
    for height in (140, 160, 200):
        window.lab.jump_to(HEIGHT, height)
        for _ in range(12):
            window.draw()
            window.lab.advance(1.1)


@pytest.fixture
def texts(monkeypatch):
    """Every text that the window draws, except the numbers in the boxes."""
    drawn = []
    real_draw_text = body_lab.draw_text

    def watched_draw_text(surface, text, *others):
        drawn.append(text)
        return real_draw_text(surface, text, *others)

    monkeypatch.setattr(body_lab, "draw_text", watched_draw_text)
    return drawn


def test_an_impossible_start_is_said_and_not_drawn(window, texts, monkeypatch):
    monkeypatch.setattr(body_sliders, "is_usable", lambda *about: False)
    monkeypatch.setattr(body_sliders, "find_position", lambda *about: (None, REACH))
    window.lab.jump_to(HEIGHT, 150)
    window.draw()

    assert "This climber can't hold the start position." in texts
    assert count_pixels(window.surface, SHIRT_COLOR) == 0


def test_help_and_pause_are_shown(window, texts):
    fill_strips(window.lab)
    window.send(press(pygame.K_SPACE))
    window.draw()
    assert window.lab.help_message() in texts
    assert any(text.startswith("Move") and text.endswith("(paused)") for text in texts)


def test_the_windows_own_loop(make_lab, monkeypatch):  # noqa: F811
    drawn = []  # for every frame: the wall that was drawn, and with numbers or not

    class WatchedPicture(WallPicture):
        def __init__(self, wall):
            super().__init__(wall)
            self.wall = wall

        def draw(self, surface):
            super().draw(surface)
            drawn.append((self.wall, self.show_numbers))

    monkeypatch.setattr(body_lab, "WallPicture", WatchedPicture)
    lab = make_lab()
    first_wall = lab.wall
    # N, then the next wall, then the window is closed.
    for event in (press(pygame.K_n), press(pygame.K_UP), pygame.event.Event(pygame.QUIT)):
        pygame.event.post(event)
    body_lab.show(lab)

    # The new wall is drawn, and the numbers are still hidden.
    assert drawn == [(lab.wall, False)]
    assert lab.wall != first_wall


@pytest.fixture
def saved_files(tmp_path, monkeypatch):
    """A climber.json and two untrained networks, in a folder of their own.

    Gives a list with the file of every network that is loaded.
    """
    path = tmp_path / "climber.json"
    path.write_text(json.dumps(OWN), encoding="utf-8")
    before = path.read_bytes()
    move_path, waste_path = tmp_path / "move.pt", tmp_path / "waste.pt"
    save_network(move_path, MoveNetwork(), OWN, asdict(CONFIG))
    save_network(waste_path, WasteNetwork(), OWN, asdict(CONFIG))

    loaded = []
    real_load_network = chosen_climber.load_network

    def watched_load_network(path, *others):
        loaded.append(path)
        return real_load_network(path, *others)

    monkeypatch.setattr(chosen_climber, "MOVE_NETWORK_PATH", move_path)
    monkeypatch.setattr(chosen_climber, "WASTE_NETWORK_PATH", waste_path)
    monkeypatch.setattr(chosen_climber, "load_network", watched_load_network)
    monkeypatch.setattr(body_lab, "load_config", lambda path: CONFIG)
    monkeypatch.setattr(
        body_options,
        "load_climber_measurements",
        lambda folder: load_climber_measurements(tmp_path),
    )
    yield loaded
    assert path.read_bytes() == before  # nothing ever changes the file


def test_networks_are_loaded_once_and_know_the_body(saved_files, monkeypatch):
    own_bodies = []
    real_build_climbers = body_lab.build_climbers

    def watched_build_climbers(network, waste_network, climbing, own_body):
        own_bodies.append(own_body)
        return real_build_climbers(network, waste_network, climbing, own_body)

    monkeypatch.setattr(body_lab, "build_climbers", watched_build_climbers)
    lab = body_lab.load_lab(SEED, dict(OWN))
    try:
        fill_strips(lab)
        lab.jump_to(HEIGHT, 200)
        lab.jump_to(WEIGHT, 90)
        assert len(saved_files) == 2  # the two networks, each once
        # 45 / 60 kg at my own height, and 45 / 90 kg at 200 cm.
        assert own_bodies[0] == OwnBody(strength_ratio=0.75, scale=1.0)
        assert own_bodies[-1] == OwnBody(0.5, pytest.approx(160.7 / 200))
    finally:
        lab.close()


@pytest.mark.parametrize(
    "arguments, weight, strength",
    [
        ([], 60, 45),
        (["--weight", "72.5"], 72.5, 45),
        (["--weight", "80", "--strength", "20"], 80, 20),
    ],
)
def test_options_replace_my_own_values(
    saved_files, monkeypatch, arguments, weight, strength
):
    shown = []
    monkeypatch.setattr(body_lab, "show", shown.append)
    body_lab.main(["--seed", str(SEED), *arguments])

    lab = shown[0]
    assert lab.own == {HEIGHT: 160.7, WEIGHT: weight, STRENGTH: strength}
    assert (lab.body.weight, lab.body.hand_strength) == (weight, strength)


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--seed", "40000"], "test wall"),
        (["--seed", "3", "--weight", "120"], "from 40 to 100 kg, not 120"),
    ],
)
def test_the_script_stops_with_a_message(saved_files, arguments, message):
    with pytest.raises(SystemExit, match=message):
        body_lab.main(arguments)
