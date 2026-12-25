"""The window is drawn without a screen, as in test_drawing.py."""

from dataclasses import replace

import pygame
import pytest

import drawing
import height_lab
import height_slider
from attempt import FINISHED
from colors import (
    BOX_CHOSEN_COLOR,
    BOX_ENERGY_COLOR,
    BOX_FELL_COLOR,
    BOX_FINISHED_COLOR,
    BOX_NO_MOVES_COLOR,
    BOX_NO_START_COLOR,
    EFFORT_HIGH_COLOR,
    SHIRT_COLOR,
)
from height_lab import BAR_HEIGHT, draw_lab, handle_event, make_bar
from height_slider import NO_START, STRIP_HEIGHTS
from network_climber import NO_NEW_MOVES
from pictures import WallPicture
from rules import BALANCE, ENERGY, REACH, STRENGTH
from test_drawing import click, count_pixels, no_screen, press  # noqa: F401
from test_height_slider import SEED, careful_chooser, make_lab  # noqa: F401


class Window:
    """Everything the window's own loop has, to use one event at a time."""

    def __init__(self, lab):
        self.lab = lab
        self.surface = drawing.open_window(lab.wall, extra_height=BAR_HEIGHT)
        self.bar = make_bar(lab.wall)
        self.wall_picture = WallPicture(lab.wall)
        self.slider_y = self.bar.top + height_lab.SLIDER_Y

    def send(self, event):
        handle_event(event, self.lab, self.wall_picture, self.bar)

    def draw(self):
        draw_lab(self.surface, self.lab, self.wall_picture, self.bar)

    def slider_place(self, height):
        return round(self.bar.slider.x_of(height)), self.slider_y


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


def test_dragging_the_slider_with_the_mouse(window):
    lab = window.lab
    window.send(move_mouse(window.slider_place(150), pressed=False))
    assert lab.height == 160.7  # only moving over it does nothing

    window.send(click(window.slider_place(165)))
    assert (lab.height, lab.player) == (165, None)
    window.draw()
    window.send(move_mouse((window.slider_place(190)[0], 5)))  # may leave the slider
    assert (lab.height, lab.player) == (190, None)
    window.send(release_mouse((0, 0)))
    assert lab.height == 190
    assert lab.player is not None

    window.send(move_mouse(window.slider_place(150)))
    assert lab.height == 190  # after letting go, it stays


def test_clicking_every_box_jumps_to_its_height(window):
    for height in STRIP_HEIGHTS:
        window.send(click(window.bar.box(height).center))
        assert window.lab.height == height
        assert window.lab.player is not None
        window.send(release_mouse(window.bar.box(height).center))
        assert window.lab.height == height


def test_boxes_are_under_their_heights_and_do_not_overlap(window):
    boxes = [window.bar.box(height) for height in STRIP_HEIGHTS]
    for height, box in zip(STRIP_HEIGHTS, boxes):
        assert box.centerx == window.slider_place(height)[0]
        assert window.surface.get_rect().contains(box)
        assert not window.bar.is_on_slider(box.midtop)
    for left, right in zip(boxes, boxes[1:]):
        assert left.right < right.left


def test_keys(window):
    lab = window.lab
    window.send(press(pygame.K_RIGHT))
    assert (lab.height, lab.player) == (161, None)
    window.send(release_key(pygame.K_RIGHT))
    assert lab.player is not None
    window.send(press(pygame.K_LEFT))
    window.send(release_key(pygame.K_LEFT))
    assert lab.height == 160

    lab.advance(1)
    window.send(press(pygame.K_SPACE))
    lab.advance(1)
    assert (lab.player.time, lab.player.paused) == (1, True)
    window.send(press(pygame.K_r))
    assert (lab.player.time, lab.player.paused) == (0, False)

    window.send(press(pygame.K_UP))
    assert (lab.seed, lab.height) == (SEED + 1, 160)
    window.send(press(pygame.K_DOWN))
    assert lab.seed == SEED

    window.send(press(pygame.K_s))
    assert lab.solver_message() != ""

    # While the slider is dragged there is no climb to pause or replay.
    window.send(click(window.slider_place(170)))
    window.send(press(pygame.K_SPACE))
    window.send(press(pygame.K_r))
    assert lab.player is None


def test_every_box_has_the_color_of_its_ending(window, monkeypatch):
    colors = {
        FINISHED: BOX_FINISHED_COLOR,
        REACH: BOX_FELL_COLOR,
        BALANCE: BOX_FELL_COLOR,
        STRENGTH: BOX_FELL_COLOR,
        ENERGY: BOX_ENERGY_COLOR,
        NO_NEW_MOVES: BOX_NO_MOVES_COLOR,
        NO_START: BOX_NO_START_COLOR,
    }
    assert len(set(colors.values())) == 5  # all three falls are red
    endings = (list(colors) * 3)[:13]
    strip = dict(zip(STRIP_HEIGHTS, endings))
    monkeypatch.setitem(window.lab._strips, SEED, strip)
    window.lab.jump_to(150)
    window.draw()

    for height, ending in strip.items():
        box = window.bar.box(height)
        # Near the left edge, where the number does not reach.
        assert window.surface.get_at((box.left + 4, box.centery))[:3] == colors[ending]
    chosen = window.bar.box(150)
    assert window.surface.get_at((chosen.centerx, chosen.top - 2))[:3] == BOX_CHOSEN_COLOR


def test_the_effort_bar_is_only_there_during_a_climb(window, monkeypatch):
    def red_pixels():
        window.draw()
        x = drawing.panel_x(window.surface)
        panel = window.surface.subsurface((x, 0, drawing.PANEL_WIDTH, window.bar.top))
        return count_pixels(panel, EFFORT_HIGH_COLOR)

    player = window.lab.player
    frame = replace(player.frame(), effort=0.9)  # the energy is 100, so green
    monkeypatch.setattr(player, "frame", lambda: frame)
    filled = round((drawing.PANEL_WIDTH - drawing.MARGIN) * 0.9)
    assert red_pixels() == filled * drawing.BAR_THICKNESS

    window.lab.drag_to(170)
    assert red_pixels() == 0


def test_the_climber_grows_while_dragging(window):
    shirts = []
    for height in (140, 170, 200):
        window.lab.drag_to(height)
        window.draw()
        shirts.append(count_pixels(window.surface, SHIRT_COLOR))
    assert shirts[0] < shirts[1] < shirts[2]


def test_every_moment_of_every_climb_can_be_drawn(make_lab):  # noqa: F811
    window = Window(make_lab(chooser_for=careful_chooser))
    for height in (140, 160, 200):
        window.lab.jump_to(height)
        for _ in range(12):
            window.draw()
            window.lab.advance(1.1)


def test_an_impossible_start_is_said_and_not_drawn(window, monkeypatch):
    texts = []
    real_draw_text = height_lab.draw_text

    def watched_draw_text(surface, text, *others):
        texts.append(text)
        return real_draw_text(surface, text, *others)

    monkeypatch.setattr(height_lab, "draw_text", watched_draw_text)
    monkeypatch.setattr(height_slider, "is_usable", lambda *about: False)
    monkeypatch.setattr(height_slider, "find_position", lambda *about: (None, REACH))
    window.lab.jump_to(150)
    window.draw()

    assert "At this height, the climber can't hold the start position." in texts
    assert count_pixels(window.surface, SHIRT_COLOR) == 0


def test_the_windows_own_loop(make_lab, monkeypatch):  # noqa: F811
    drawn = []  # for every frame: the wall that was drawn, and with numbers or not

    class WatchedPicture(WallPicture):
        def __init__(self, wall):
            super().__init__(wall)
            self.wall = wall

        def draw(self, surface):
            super().draw(surface)
            drawn.append((self.wall, self.show_numbers))

    monkeypatch.setattr(height_lab, "WallPicture", WatchedPicture)
    lab = make_lab()
    first_wall = lab.wall
    # N, then the next wall, then the window is closed.
    for event in (press(pygame.K_n), press(pygame.K_UP), pygame.event.Event(pygame.QUIT)):
        pygame.event.post(event)
    height_lab.show(lab)

    # The new wall is drawn, and the numbers are still hidden.
    assert drawn == [(lab.wall, False)]
    assert lab.wall != first_wall


def test_a_test_wall_stops_the_script_with_a_message(monkeypatch):
    monkeypatch.setattr(
        height_lab, "load_climber_measurements", lambda folder: {"height": 170}
    )
    with pytest.raises(SystemExit, match="test wall"):
        height_lab.load_lab(40000)
